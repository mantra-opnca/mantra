//! Writes the Stage 0 project fixtures (`just project-fixtures`). Run from the repository root.

use mantra_project::fixtures::{fixture_bytes, stage0_fixtures, FIXTURES_DIR};
use std::path::Path;

fn main() {
    let root = Path::new(".");
    let fixtures = stage0_fixtures(root).expect("fixtures build from the committed inputs");
    for (name, value) in fixtures {
        let path = root.join(FIXTURES_DIR).join(&name);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).expect("fixture directory");
        }
        std::fs::write(&path, fixture_bytes(&value)).expect("write fixture");
        println!("wrote {}", path.display());
    }
}
