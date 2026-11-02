//! Writes the catalog figures (issue #87, slice 2) to `validation/plotting/catalog/` as
//! `mantra.plot-spec/v1alpha2` JSON, for `validation/scripts/plotting_evidence.py` to render
//! through `mantra plot render`. Run from the repository root.

#[path = "../tests/support/catalog_figures.rs"]
mod catalog_figures;

fn main() {
    let dir = std::path::Path::new("validation/plotting/catalog");
    std::fs::create_dir_all(dir).expect("catalog directory");
    for (name, figure) in catalog_figures::catalog() {
        let problems = figure.problems(&[]);
        assert!(problems.is_empty(), "{name}: {problems:?}");
        std::fs::write(
            dir.join(format!("{name}.figure.json")),
            mantra_plot::to_json(&figure),
        )
        .expect("write");
    }
    println!("wrote {}", dir.display());
}
