use std::path::Path;

#[test]
fn the_committed_plot_spec_fixture_is_what_the_timeline_builder_writes() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let bytes = std::fs::read(root.join("fixtures/one_compartment_oral.events.json")).unwrap();
    let document = mantra_data::load_event_document(&bytes).unwrap().document;
    let subject = document.records[0].subject.0.clone();
    let spec = mantra_plot::timeline::event_timeline(&document, Some(&subject));
    let expected = mantra_plot::to_json(&spec);
    let path = root.join("validation/project/fixtures/plot_spec_event_timeline.json");
    let committed = std::fs::read(&path).expect("run `just project-fixtures`");
    assert_eq!(committed, expected, "run `just project-fixtures`");
    let back = mantra_plot::read_figure(&committed, &[]).unwrap();
    assert_eq!(back, spec);
}

#[test]
fn the_v1alpha1_fixture_migrates_to_what_the_builder_writes_today() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let old = std::fs::read(
        root.join("validation/project/fixtures/plot_spec_event_timeline.v1alpha1.json"),
    )
    .unwrap();
    let migrated = mantra_plot::read_figure(&old, &[]).unwrap();
    let bytes = std::fs::read(root.join("fixtures/one_compartment_oral.events.json")).unwrap();
    let document = mantra_data::load_event_document(&bytes).unwrap().document;
    let subject = document.records[0].subject.0.clone();
    let today = mantra_plot::timeline::event_timeline(&document, Some(&subject));
    // Same marks, lanes, labels and notes; the builder now also records each mark's record
    // identity and names itself, which v1alpha1 could not.
    let mut flat_today = mantra_plot::flat(&today);
    for series in &mut flat_today.series {
        // The record identity is today's own: every mark names its subject and source row.
        assert_eq!(series.records.len(), series.points.len());
        assert!(series
            .records
            .iter()
            .all(|r| r.subject.as_deref() == Some(subject.as_str())));
        series.records.clear();
    }
    assert_eq!(mantra_plot::flat(&migrated), flat_today);
}
