use std::path::Path;

#[test]
fn the_committed_plot_spec_fixture_is_what_the_timeline_builder_writes() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let bytes = std::fs::read(root.join("fixtures/one_compartment_oral.events.json")).unwrap();
    let document = mantra_data::load_event_document(&bytes).unwrap().document;
    let subject = document.records[0].subject.0.clone();
    let spec = mantra_plot::timeline::event_timeline(&document, Some(&subject));
    let mut expected = serde_json::to_vec_pretty(&spec).unwrap();
    expected.push(b'\n');
    let path = root.join("validation/project/fixtures/plot_spec_event_timeline.json");
    let committed = std::fs::read(&path).expect("run `just project-fixtures`");
    assert_eq!(committed, expected, "run `just project-fixtures`");
    let back: mantra_plot::PlotSpec = serde_json::from_slice(&committed).unwrap();
    assert_eq!(back, spec);
}
