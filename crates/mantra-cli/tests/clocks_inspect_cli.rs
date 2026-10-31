//! Issue #303: `inspect-model` says what a model reads of time. `reads.time` is whether it reads
//! the literal event time and in which units; `reads.clocks` lists every distinct clock as authored
//! (unit included), the contexts a read of it is evaluated in, and those where a read is not
//! guarded by its own `has_time_anchor`.

use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn inspect(label: &str, model: &str) -> Value {
    let output_path = std::env::temp_dir().join(format!(
        "mantra-clocks-inspect-{label}-{}",
        std::process::id()
    ));
    let output = Command::new(env!("CARGO_BIN_EXE_mantra"))
        .current_dir(root())
        .args(["inspect-model", model, "--output"])
        .arg(&output_path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{model}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let json = serde_json::from_slice(&fs::read(&output_path).unwrap()).unwrap();
    let _ = fs::remove_file(output_path);
    json
}

#[test]
fn inspect_model_lists_the_literal_time_and_every_clock_a_model_reads() {
    let sine = inspect(
        "sine",
        "validation/clocks/fixtures/sine_elimination.model.json",
    );
    assert_eq!(
        sine["reads"],
        json!({"time": {"read": true, "units": [{"symbol": "h"}]}, "clocks": []})
    );

    let prehistory = inspect(
        "prehistory",
        "validation/clocks/fixtures/prehistory.model.json",
    );
    let clocks = prehistory["reads"]["clocks"].as_array().unwrap();
    assert_eq!(clocks.len(), 1, "{clocks:?}");
    assert_eq!(
        clocks[0],
        json!({"op": "time_since", "anchor": {"kind": "marker", "series": "BIRTH"},
               "select": "first", "side": "after", "unit": {"symbol": "d"},
               "contexts": ["dynamics"], "unguarded": ["dynamics"]})
    );

    let plain = inspect("plain", "fixtures/one_compartment_oral.model.json");
    assert_eq!(
        plain["reads"],
        json!({"time": {"read": false, "units": []}, "clocks": []})
    );
}
