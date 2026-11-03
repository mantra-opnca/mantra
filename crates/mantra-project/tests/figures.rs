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
