//! Plotset source rules and comparison standings over the committed store (issue #87, slice 4).
//! Read only: nothing here writes into the fixture.

use mantra_project::figures::{
    comparison_standings, prepare_plotset, resolve_source, Plotset, SourceRule,
};
use mantra_project::fixtures::STORE_FIXTURE;
use mantra_project::{Agent, Recorder, Store};
use std::path::{Path, PathBuf};

fn store() -> Store {
    let root: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(STORE_FIXTURE);
    Store::open(&root).unwrap()
}

fn recorder() -> Recorder {
    Recorder {
        agent: Agent {
            frontend: "mantra".into(),
            user: None,
        },
        recorded_at: "2026-11-03T12:00:00Z".into(),
    }
}

#[test]
fn a_figure_reading_compared_attempts_records_how_the_comparison_stands_each() {
    let store = store();
    let reference = "import-20261017-120000-0001".to_string();
    let indeterminate = "import-20261017-120000-0003".to_string();
    let standings =
        comparison_standings(&store, &[reference.clone(), indeterminate.clone()]).unwrap();
    assert_eq!(standings.len(), 2);
    let by_attempt = |a: &str| standings.iter().find(|s| s.attempt_id == a).unwrap();
    assert_eq!(by_attempt(&reference).standing, "reference");
    let standing = by_attempt(&indeterminate);
    assert_eq!(standing.standing, "indeterminate");
    assert!(standing.reason.as_deref().is_some_and(|r| !r.is_empty()));
    // One attempt is no comparison; attempts no comparison holds give none.
    assert!(
        comparison_standings(&store, std::slice::from_ref(&reference))
            .unwrap()
            .is_empty()
    );
    assert!(
        comparison_standings(&store, &[reference, "import-elsewhere".into()])
            .unwrap()
            .is_empty()
    );
}

#[test]
fn each_source_rule_resolves_to_a_run_and_a_rule_that_names_none_is_refused_by_name() {
    let store = store();
    let by_ref = resolve_source(
        &store,
        "fit",
        &SourceRule::Ref {
            name: "golden".into(),
        },
    )
    .unwrap();
    assert_eq!(
        by_ref.attempt_id.as_deref(),
        Some("import-20261017-120000-0001")
    );
    assert!(by_ref.run_id.starts_with("run-"));
    assert_eq!(by_ref.command, "fit");
    let pinned = resolve_source(
        &store,
        "fit",
        &SourceRule::Attempt {
            attempt: "import-20261017-120000-0001".into(),
        },
    )
    .unwrap();
    assert_eq!(pinned.run_id, by_ref.run_id);
    let analysis = store
        .attempt("import-20261017-120000-0001")
        .unwrap()
        .analysis_id;
    let latest = resolve_source(&store, "fit", &SourceRule::Latest { analysis }).unwrap();
    assert_eq!(
        latest.attempt_id.as_deref(),
        Some("import-20261017-120000-0001")
    );
    assert_eq!(latest.run_id, by_ref.run_id);
    let refused = |rule: SourceRule| {
        resolve_source(&store, "fit", &rule)
            .unwrap_err()
            .to_string()
    };
    // `base-fit` names an analysis of the store that has no attempt.
    assert!(refused(SourceRule::Latest {
        analysis: "base-fit".into()
    })
    .contains("has no ended attempt with a run"));
    assert!(refused(SourceRule::Ref {
        name: "base".into()
    })
    .contains("not a run or attempt"));
    assert!(refused(SourceRule::Ref {
        name: "nowhere".into()
    })
    .contains("no ref nowhere"));
    assert!(refused(SourceRule::Run {
        run: "run-missing".into()
    })
    .contains("is not in the project"));
}

#[test]
fn a_plotset_is_prepared_with_its_pins_checked_and_a_theme_that_is_not_recorded_refused() {
    let store = store();
    let document: Plotset = serde_json::from_value(serde_json::json!({
        "schema_version": "mantra.plotset/v1alpha1",
        "name": "report",
        "theme": {"base": "print"},
        "sources": {"fit": {"kind": "attempt", "attempt": "import-20261017-120000-0001"}},
        "plots": [{"name": "trace", "builder": "trace", "arguments": [{"source": "fit"}]}]
    }))
    .unwrap();
    let prepared = prepare_plotset(&store, document.clone(), None, &recorder()).unwrap();
    prepared.validate().unwrap();
    assert!(prepared.plotset_id.starts_with("pls:"));
    let mut sepia = document.clone();
    sepia.theme.base = "sepia".into();
    let error = prepare_plotset(&store, sepia, None, &recorder())
        .unwrap_err()
        .to_string();
    assert!(error.contains("neither a built-in"), "{error}");
    // A plot's own base is held to the same rule, and named by its place.
    let mut own = document.clone();
    own.plots[0].theme_base = Some("dark".into());
    let prepared = prepare_plotset(&store, own.clone(), None, &recorder()).unwrap();
    prepared.validate().unwrap();
    assert_eq!(prepared.theme_base_of(&prepared.plots[0]), "dark");
    assert_eq!(prepared.theme.base, "print");
    own.plots[0].theme_base = Some("sepia".into());
    let error = prepare_plotset(&store, own, None, &recorder())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("plots[0].theme_base `sepia` is neither a built-in"),
        "{error}"
    );
    // A plot's base given by a ref name is pinned to the record's id. Issue #471.
    let dir = std::env::temp_dir().join(format!("mantra-own-base-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let scratch = Store::init(
        &dir,
        mantra_project::Project {
            schema_version: mantra_project::PROJECT_SCHEMA.into(),
            project_id: "proj-20261018-090000-0471".into(),
            name: "themes".into(),
            created_at: recorder().recorded_at,
            layout_version: mantra_project::layout::LAYOUT_VERSION,
            store: mantra_project::StoreDeclaration::Local,
        },
    )
    .unwrap();
    let house = mantra_project::figures::ThemeRecord {
        schema_version: mantra_project::THEME_RECORD_SCHEMA.into(),
        theme_id: String::new(),
        theme: mantra_plot_spec::Theme::dark(),
        derived_from: None,
        note: None,
        recorded_at: recorder().recorded_at,
        agent: recorder().agent,
    }
    .with_id()
    .unwrap();
    let mut named = document.clone();
    named.sources.insert(
        "fit".into(),
        SourceRule::Ref {
            name: "later".into(),
        },
    );
    named.plots[0].theme_base = Some(house.theme_id.clone());
    // The store refuses a plotset whose plot names a theme it does not hold.
    let mut unheld = named.clone();
    unheld.recorded_at = recorder().recorded_at;
    unheld.agent = Some(recorder().agent);
    let unheld = unheld.with_id().unwrap();
    let error = scratch.record_plotset(&unheld).unwrap_err().to_string();
    assert!(
        error.contains(&format!("theme {} is not in the project", house.theme_id)),
        "{error}"
    );
    scratch.record_theme(&house).unwrap();
    scratch.record_plotset(&unheld).unwrap();
    scratch
        .update_refs(None, |refs| {
            refs.insert(
                "house".into(),
                mantra_project::RefTarget {
                    kind: mantra_project::RefKind::Theme,
                    id: house.theme_id.clone(),
                },
            );
        })
        .unwrap();
    named.plots[0].theme_base = Some("house".into());
    let pinned = prepare_plotset(&scratch, named, None, &recorder()).unwrap();
    assert_eq!(pinned.plots[0].theme_base.as_ref(), Some(&house.theme_id));
    let _ = std::fs::remove_dir_all(&dir);
    let mut absent = document;
    absent.sources.insert(
        "fit".into(),
        SourceRule::Attempt {
            attempt: "import-elsewhere".into(),
        },
    );
    let error = prepare_plotset(&store, absent, None, &recorder())
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("attempt import-elsewhere is not in the project"),
        "{error}"
    );
}

/// A plot that runs two named checks and reads both summaries, beside a plot the inputs could
/// not supply (issue #380).
fn paired_document() -> Plotset {
    serde_json::from_value(serde_json::json!({
        "schema_version": "mantra.plotset/v1alpha1",
        "name": "covariates",
        "sources": {
            "base": {"kind": "attempt", "attempt": "import-20261017-120000-0001"},
            "full": {"kind": "ref", "name": "golden"}
        },
        "documents": {"request": {"bins": 4}},
        "plots": [{
            "name": "vpc-pair",
            "builder": "vpc",
            "checks": [
                {"name": "base", "command": "vpc", "arguments": [
                    {"source": "base", "part": "model"}, "--request", {"document": "request"}
                ]},
                {"name": "full", "command": "vpc", "arguments": [
                    {"source": "full", "part": "model"}, "--request", {"document": "request"}
                ]}
            ],
            "arguments": [{"summary_of": "base"}, "--against", {"summary_of": "full"}]
        }],
        "omitted": [
            {"name": "frem-ridges", "builder": "covariate-effects", "reason": "the FREM report retained no draws"}
        ]
    }))
    .unwrap()
}

#[test]
fn named_checks_are_read_by_name_and_an_omitted_plot_keeps_its_reason() {
    let document = paired_document();
    assert!(document.problems().is_empty(), "{:?}", document.problems());
    let plot = document.plot("vpc-pair").unwrap();
    let names: Vec<Option<&str>> = plot
        .all_checks()
        .iter()
        .map(|c| c.name.as_deref())
        .collect();
    assert_eq!(names, [Some("base"), Some("full")]);
    let placeholders: Vec<String> = plot.arguments.iter().map(|a| a.placeholder()).collect();
    assert_eq!(
        placeholders,
        ["<summary:base>", "--against", "<summary:full>"]
    );
    assert!(document.plot("frem-ridges").is_none());

    // Recorded, the omitted plot and the named checks are part of the content the id covers.
    let store = store();
    let prepared = prepare_plotset(&store, document.clone(), None, &recorder()).unwrap();
    prepared.validate().unwrap();
    assert_eq!(prepared.omitted, document.omitted);
    let mut without = document.clone();
    without.omitted.clear();
    let other = prepare_plotset(&store, without.clone(), None, &recorder()).unwrap();
    assert_ne!(other.plotset_id, prepared.plotset_id);
    // A plotset with neither writes neither field, so an earlier plotset's id does not move.
    without.plots[0].checks.clear();
    without.plots[0].arguments.clear();
    let text = serde_json::to_string(&without).unwrap();
    assert!(
        !text.contains("omitted") && !text.contains("checks"),
        "{text}"
    );

    // A recorded plotset is held to its id, its time and agent, and a theme that exists.
    let mut renamed = prepared.clone();
    renamed.name = "other".into();
    let error = renamed.validate().unwrap_err();
    assert!(error.contains("is not its content's id"), "{error}");
    let mut anonymous = prepared.clone();
    anonymous.agent = None;
    let error = anonymous.with_id().unwrap().validate().unwrap_err();
    assert_eq!(error, "a recorded plotset has its time and agent");
    let mut sepia = prepared;
    sepia.theme.base = "sepia".into();
    let error = sepia.with_id().unwrap().validate().unwrap_err();
    assert!(
        error.starts_with("theme.base `sepia` is neither a built-in"),
        "{error}"
    );
}

#[test]
fn a_plotset_names_every_problem_of_its_checks_arguments_and_omitted_plots() {
    let plotset: Plotset = serde_json::from_value(serde_json::json!({
        "schema_version": "mantra.plotset/v0",
        "name": "bad name",
        "theme": {"base": " ", "patches": [3]},
        "size": {"width": 0.0, "height": 480.0, "dpi": 192.0},
        "formats": [],
        "sources": {
            "fit": {"kind": "run", "run": " "},
            "a b": {"kind": "ref", "name": ""},
            "late": {"kind": "latest", "analysis": ""},
            "att": {"kind": "attempt", "attempt": ""}
        },
        "documents": {"req": {}, "bad doc": {}},
        "plots": [
            {
                "name": "bad/name",
                "builder": " ",
                "size": {"width": 720.0, "height": -1.0, "dpi": 192.0},
                "theme_base": " ",
                "theme_patches": [1],
                "formats": ["svg", "svg"],
                "check": {"name": "single", "command": "vpc", "arguments": [{"summary": true}]},
                "checks": [
                    {"name": "base", "command": "vpc", "arguments": []},
                    {"name": "base", "command": "vpc", "arguments": []},
                    {"name": "no/pe", "command": "nca-check", "arguments": []},
                    {"command": "vpc", "arguments": []}
                ],
                "arguments": [
                    {"summary_of": "other"},
                    {"part": "model", "document": "req"},
                    {"document": "nowhere"},
                    {"summary": false}
                ]
            },
            {
                "name": "pair",
                "builder": "vpc",
                "checks": [
                    {"name": "base", "command": "vpc", "arguments": [{"source": "fit"}]},
                    {"name": "full", "command": "vpc", "arguments": []}
                ],
                "arguments": [{"summary_of": "base"}, {"summary_of": "ghost"}]
            },
            {"name": "lone", "builder": "vpc", "check": {"command": "vpc", "arguments": []}}
        ],
        "omitted": [
            {"name": "pair", "builder": "x", "reason": "r"},
            {"name": "bad name", "builder": "x", "reason": " "},
            {"name": "twice", "builder": "x", "reason": "r"},
            {"name": "twice", "builder": "x", "reason": "r"}
        ],
        "aliases": {"an:1": " "}
    }))
    .unwrap();
    let problems = plotset.problems();
    for expected in [
        "schema_version: `mantra.plotset/v0` is not mantra.plotset/v1alpha1",
        "name: `bad name` is not letters, digits, `-`, `_` and `.`",
        "size.width: 0 is not positive",
        "formats: at least one format",
        "plots[0].formats: a format is listed twice",
        "theme.patches: a merge patch is a JSON object",
        "theme.base: a built-in theme or a theme record",
        "sources: `a b` is not letters, digits, `-`, `_` and `.`",
        "documents: `bad doc` is not letters, digits, `-`, `_` and `.`",
        "sources.fit: the rule names nothing",
        "sources.a b: the rule names nothing",
        "sources.late: the rule names nothing",
        "sources.att: the rule names nothing",
        "plots[0].name: `bad/name` is not letters, digits, `-`, `_` and `.`",
        "plots[0].builder: a `mantra plot` builder",
        "plots[0].size.height: -1 is not positive",
        "plots[0].theme_base: a built-in theme or a theme record",
        "plots[0].theme_patches: a merge patch is a JSON object",
        "plots[0].check.arguments[0]: a summary is what the plot's check writes; only the plot's own arguments read it, after a check",
        "plots[0].check: a single check takes no name",
        "plots[0]: a plot has a `check` or `checks`, not both",
        "plots[0].checks[1]: a second check named `base`",
        "plots[0].checks[2]: `no/pe` is not a name (letters, digits, `-`, `_` and `.`)",
        "plots[0].checks[3]: a check among `checks` has a name",
        "plots[0].arguments[0]: no check `other` is declared among the plot's `checks` (its single `check` is read by `{\"summary\": true}`)",
        "plots[0].arguments[1]: `part` belongs to a source",
        "plots[0].arguments[2]: no document `nowhere` is declared",
        "plots[0].arguments[3]: `summary` is `true` or absent",
        "plots[0]: the check `base`'s summary is read by no argument (`{\"summary_of\": \"base\"}`)",
        "plots[1].arguments[1]: no check `ghost` is declared among the plot's `checks`",
        "plots[1]: the check `full`'s summary is read by no argument (`{\"summary_of\": \"full\"}`)",
        "plots[2]: the check's summary is read by no argument (`{\"summary\": true}`)",
        "omitted[0] (pair): `pair` is named twice",
        "omitted[1] (bad name).name: `bad name` is not letters, digits, `-`, `_` and `.`",
        "omitted[1] (bad name): an omitted plot states its reason",
        "omitted[3] (twice): `twice` is named twice",
        "sources.late: no plot reads it",
        "documents.bad doc: no plot reads it",
        "aliases: an alias maps an id to a display text, neither empty",
    ] {
        assert!(
            problems.iter().any(|p| p == expected),
            "{expected}\n{problems:#?}"
        );
    }
    // What is sound is not named: the read source and document, the first of two omitted
    // plots of one name, and the named check an argument reads.
    for absent in [
        "sources.fit: no plot reads it",
        "documents.req: no plot reads it",
        "omitted[2] (twice)",
        "plots[1]: the check `base`",
    ] {
        assert!(
            !problems.iter().any(|p| p.contains(absent)),
            "{absent}\n{problems:#?}"
        );
    }
    // No plot at all is a problem of its own.
    let mut empty = paired_document();
    empty.plots.clear();
    assert!(empty
        .problems()
        .contains(&"plots: a plotset holds at least one plot".to_string()));
}
