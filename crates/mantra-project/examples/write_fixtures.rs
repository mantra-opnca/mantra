//! Writes the Stage 0 project fixtures (`just project-fixtures`). Run from the repository root.

use mantra_project::fixtures::{
    fixture_bytes, stage0_fixtures, stage2_fixtures, store_fixture, FIXTURES_DIR, STORE_FIXTURE,
};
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
    let store = root.join(STORE_FIXTURE);
    store_fixture(root, &store).expect("the store fixture builds from the committed inputs");
    println!("wrote {}", store.display());
    for (name, value) in stage2_fixtures(&store).expect("the Stage 2 fixtures read from the store")
    {
        let path = root.join(FIXTURES_DIR).join(&name);
        std::fs::write(&path, fixture_bytes(&value)).expect("write fixture");
        println!("wrote {}", path.display());
    }
}
