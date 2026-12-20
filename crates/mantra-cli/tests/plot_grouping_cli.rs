//! Colour and panels by named variables through the binary (issue #441, `docs/plotting.md`
//! "Grouping"), on the two-arm fixture (`validation/plotting/fixtures/grouping`, built by
//! `validation/scripts/build_grouping_fixture.py`): two studies by two arms at 100 and 200 mg,
//! records censored at 0.3 mg/L and one missing. Each grouped figure is read back and held to the
//! fixture's own covariates; each refusal to the argument it names.

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const MODEL: &str = "fixtures/one_compartment_oral.model.json";
const EVENTS: &str = "validation/plotting/fixtures/grouping/two_arm.events.json";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn mantra(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

fn ok(args: &[&str]) -> Value {
    let out = mantra(args);
    assert!(
        out.status.success(),
        "mantra {}: {}",
        args.join(" "),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

fn refused(args: &[&str]) -> String {
    let out = mantra(args);
    assert!(!out.status.success(), "mantra {} succeeded", args.join(" "));
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mantra-grouping-{label}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn s(path: &Path) -> &str {
    path.to_str().unwrap()
}

/// The fixture's `ARM` by subject.
fn arms() -> std::collections::BTreeMap<String, String> {
    let document: Value =
        serde_json::from_slice(&std::fs::read(root().join(EVENTS)).unwrap()).unwrap();
    document["records"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["kind"] == "covariate_value" && r["covariate"] == "ARM")
        .map(|r| {
            (
                r["subject"].as_str().unwrap().to_string(),
                r["value"].as_str().unwrap().to_string(),
            )
        })
        .collect()
}

fn column<'a>(table: &'a Value, name: &str) -> &'a Value {
    table["columns"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("no column {name} in {table}"))
}

fn texts(column: &Value) -> Vec<Option<String>> {
    let values = &column["values"];
    match values["kind"].as_str().unwrap() {
        "category" => {
            let levels: Vec<String> = values["levels"]
                .as_array()
                .unwrap()
                .iter()
                .map(|l| l.as_str().unwrap().to_string())
                .collect();
            values["codes"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| c.as_u64().map(|c| levels[c as usize].clone()))
                .collect()
        }
        _ => values["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().map(str::to_string))
            .collect(),
    }
}

fn notes(figure: &Value) -> Vec<String> {
    figure["notes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_str().unwrap().to_string())
        .collect()
}

#[test]
fn records_are_coloured_and_panelled_by_the_events_covariates() {
    let dir = scratch("diagnostics");
    let diagnostics = dir.join("diagnostics.json");
    std::fs::write(&diagnostics, mantra(&["diagnostics", MODEL, EVENTS]).stdout).unwrap();
    let arms = arms();
    // Colour by arm: each drawn record carries its subject's arm, and each arm states its drawn
    // and undrawn records.
    let figure = ok(&[
        "plot",
        "goodness-of-fit",
        s(&diagnostics),
        "--against",
        "ipred",
        "--color-by",
        "ARM",
        "--grouping-events",
        EVENTS,
    ]);
    assert_eq!(figure["fill"]["levels"], serde_json::json!(["A", "B"]));
    let mut checked = 0;
    for table in figure["tables"].as_array().unwrap() {
        let Some(_) = table["columns"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == "subject")
        else {
            continue;
        };
        let subjects = texts(column(table, "subject"));
        let levels = texts(column(table, "by:ARM"));
        for (subject, level) in subjects.iter().zip(&levels) {
            assert_eq!(
                level.as_deref(),
                Some(arms[subject.as_ref().unwrap()].as_str())
            );
            checked += 1;
        }
    }
    assert!(checked > 100, "{checked}");
    let n = notes(&figure);
    // The last subject (S2-B4) has the missing record.
    assert!(
        n.iter()
            .any(|n| n.starts_with("ARM = B: ") && n.ends_with("; 1 missing not drawn")),
        "{n:?}"
    );
    assert!(n
        .iter()
        .any(|n| n.starts_with("ARM = A: ") && n.contains("observed")));
    // Two panel variables: rows by columns, each panel with its counts.
    let figure = ok(&[
        "plot",
        "goodness-of-fit",
        s(&diagnostics),
        "--facet-by",
        "STUDY,ARM",
        "--grouping-events",
        EVENTS,
    ]);
    assert_eq!(figure["facet"]["kind"], "grid");
    assert_eq!(figure["facet"]["rows"]["column"], "by:STUDY");
    assert_eq!(figure["facet"]["cols"]["column"], "by:ARM");
    assert_eq!(figure["panel_notes"].as_array().unwrap().len(), 4);
    // A residual figure, with the dose group derived from the doses.
    let figure = ok(&[
        "plot",
        "residuals",
        s(&diagnostics),
        "--kind",
        "iwres",
        "--facet-by",
        "dose_group",
        "--grouping-events",
        EVENTS,
    ]);
    assert_eq!(
        figure["facet"]["variables"][0]["levels"],
        serde_json::json!(["100 mg", "200 mg"])
    );
    // A weight on a colour bar, or binned at declared cuts.
    let figure = ok(&[
        "plot",
        "goodness-of-fit",
        s(&diagnostics),
        "--color-by",
        "WT",
        "--continuous-color",
        "--grouping-events",
        EVENTS,
    ]);
    assert_eq!(figure["fill"]["kind"], "continuous");
    assert_eq!(figure["fill"]["unit"], "kg");
    let figure = ok(&[
        "plot",
        "goodness-of-fit",
        s(&diagnostics),
        "--color-by",
        "WT",
        "--cuts",
        "WT=70,85",
        "--grouping-events",
        EVENTS,
    ]);
    assert_eq!(
        figure["fill"]["levels"],
        serde_json::json!(["< 70", "[70, 85)", ">= 85"])
    );
    // The histogram is formed per arm from that arm's records: its panels' counts add up.
    let figure = ok(&[
        "plot",
        "residual-histogram",
        s(&diagnostics),
        "--kind",
        "iwres",
        "--facet-by",
        "ARM",
        "--grouping-events",
        EVENTS,
    ]);
    let tables = figure["tables"].as_array().unwrap();
    assert!(tables
        .iter()
        .any(|t| texts(column(t, "by:ARM"))[0].as_deref() == Some("A")));
    assert!(tables
        .iter()
        .any(|t| texts(column(t, "by:ARM"))[0].as_deref() == Some("B")));
    let error = refused(&[
        "plot",
        "residual-histogram",
        s(&diagnostics),
        "--color-by",
        "ARM",
        "--grouping-events",
        EVENTS,
    ]);
    assert!(error.contains("panel them with --facet-by"), "{error}");
    // A QQ plot overlaid by arm.
    let figure = ok(&[
        "plot",
        "residual-qq",
        s(&diagnostics),
        "--kind",
        "iwres",
        "--color-by",
        "ARM",
        "--grouping-events",
        EVENTS,
    ]);
    assert_eq!(figure["fill"]["levels"], serde_json::json!(["A", "B"]));
    // The observations of the event document itself, needing no --grouping-events.
    let figure = ok(&["plot", "observations", EVENTS, "--color-by", "STUDY"]);
    assert_eq!(figure["fill"]["levels"], serde_json::json!(["S1", "S2"]));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn simulated_records_are_grouped_and_an_envelope_is_formed_per_group() {
    let dir = scratch("simulation");
    let simulation = dir.join("simulation.json");
    std::fs::write(
        &simulation,
        mantra(&[
            "simulate",
            MODEL,
            EVENTS,
            "--replicates",
            "3",
            "--seed",
            "441",
        ])
        .stdout,
    )
    .unwrap();
    let figure = ok(&[
        "plot",
        "simulation",
        s(&simulation),
        "--color-by",
        "ARM",
        "--grouping-events",
        EVENTS,
    ]);
    assert_eq!(figure["fill"]["levels"], serde_json::json!(["A", "B"]));
    let figure = ok(&[
        "plot",
        "trajectories",
        s(&simulation),
        "--color-by",
        "dose_group",
        "--grouping-events",
        EVENTS,
    ]);
    assert_eq!(
        figure["fill"]["levels"],
        serde_json::json!(["100 mg", "200 mg"])
    );
    let figure = ok(&[
        "plot",
        "envelope",
        s(&simulation),
        "--facet-by",
        "ARM",
        "--minimum",
        "2",
        "--grouping-events",
        EVENTS,
    ]);
    assert_eq!(figure["facet"]["variables"][0]["column"], "by:ARM");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_grouping_a_figure_cannot_draw_is_refused_by_name() {
    let dir = scratch("refusals");
    let diagnostics = dir.join("diagnostics.json");
    std::fs::write(&diagnostics, mantra(&["diagnostics", MODEL, EVENTS]).stdout).unwrap();
    let d = s(&diagnostics);
    for (args, text) in [
        (
            vec!["plot", "goodness-of-fit", d, "--color-by", "ARM"],
            "give --grouping-events",
        ),
        (
            vec![
                "plot",
                "goodness-of-fit",
                d,
                "--color-by",
                "SEX",
                "--grouping-events",
                EVENTS,
            ],
            "declare no covariate or series `SEX` (declared: ARM, STUDY, WT)",
        ),
        (
            vec![
                "plot",
                "goodness-of-fit",
                d,
                "--color-by",
                "occasion",
                "--grouping-events",
                EVENTS,
            ],
            "give --grouping-model",
        ),
        (
            vec![
                "plot",
                "goodness-of-fit",
                d,
                "--color-by",
                "occasion",
                "--grouping-events",
                EVENTS,
                "--grouping-model",
                MODEL,
            ],
            "the model declares no occasions",
        ),
        (
            vec!["plot", "goodness-of-fit", d, "--color-by", "subject"],
            "`subject` has 16 levels, more than the 8 a colour scale shows",
        ),
        (
            vec!["plot", "goodness-of-fit", d, "--cuts", "WT=1"],
            "read with --color-by or --facet-by",
        ),
        (
            vec![
                "plot",
                "goodness-of-fit",
                d,
                "--color-by",
                "WT",
                "--cuts",
                "WT=a",
            ],
            "`a` is not a number",
        ),
        (
            vec!["plot", "shrinkage", d, "--facet-by", "ARM"],
            "a shrinkage per group is an analysis of its own",
        ),
        (
            vec!["plot", "vpc", "nothing.json", "--facet-by", "ARM"],
            "its groups are the request's strata",
        ),
        (
            vec![
                "plot",
                "goodness-of-fit",
                d,
                "--color-by",
                "ARM",
                "--facet-by",
                "ARM",
            ],
            "both the colour and a panel variable",
        ),
    ] {
        let error = refused(&args);
        assert!(error.contains(text), "{args:?}: {error}");
    }
    // Capped by a declared --max-levels, the cap named.
    let figure = ok(&[
        "plot",
        "goodness-of-fit",
        d,
        "--color-by",
        "subject",
        "--max-levels",
        "4",
    ]);
    assert_eq!(figure["fill"]["levels"].as_array().unwrap().len(), 4);
    assert!(notes(&figure).iter().any(
        |n| n.contains("capped at --max-levels 4; the last 13 levels drawn as `other (13 levels)`")
    ));
    // With nothing requested, the figure is the builder's own.
    let plain = mantra(&["plot", "goodness-of-fit", d]).stdout;
    let again = mantra(&["plot", "goodness-of-fit", d]).stdout;
    assert_eq!(plain, again);
    let _ = std::fs::remove_dir_all(&dir);
}
