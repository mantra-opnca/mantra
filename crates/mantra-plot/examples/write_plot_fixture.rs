//! Writes `validation/project/fixtures/plot_spec_event_timeline.json` (`just project-fixtures`).
//! Run from the repository root.

fn main() {
    let bytes = std::fs::read("fixtures/one_compartment_oral.events.json").expect("events");
    let document = mantra_data::load_event_document(&bytes)
        .expect("events")
        .document;
    let subject = document.records[0].subject.0.clone();
    let spec = mantra_plot::timeline::event_timeline(&document, Some(&subject));
    let mut out = serde_json::to_vec_pretty(&spec).expect("spec");
    out.push(b'\n');
    let path = "validation/project/fixtures/plot_spec_event_timeline.json";
    std::fs::write(path, out).expect("write");
    println!("wrote {path}");
}
