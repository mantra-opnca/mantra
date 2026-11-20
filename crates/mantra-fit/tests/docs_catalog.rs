//! The documentation's lists of the optimizers that take a marginal approximation are mirrors of
//! the catalog (`OptimizerSpec::marginal_approximation`), held to it here (issue #347).

use mantra_fit::OptimizerKind;
use std::collections::BTreeSet;

/// A documented list: its file, and the rows that together list the optimizers, each by text
/// that names the row and the table cell that lists them.
type Rows = &'static [(&'static str, usize)];
const DOCS: [(&str, &str, Rows); 3] = [
    (
        "docs/agq.md",
        include_str!("../../../docs/agq.md"),
        &[(
            "supported: objective, gradient and curvature are the AGQ ones",
            1,
        )],
    ),
    (
        "docs/lower-laplace.md",
        include_str!("../../../docs/lower-laplace.md"),
        &[("| `mantra fit` | `full-fisher-rao-trust-region` |", 3)],
    ),
    (
        "docs/population-priors.md",
        include_str!("../../../docs/population-priors.md"),
        &[
            ("under `LaplaceContinuous`, AGQ or expected curvature", 1),
            ("candidates are ranked by `J`", 1),
        ],
    ),
];

#[test]
fn the_documented_marginal_approximation_optimizers_are_the_catalogs() {
    let catalog: BTreeSet<&str> = OptimizerKind::ALL.iter().map(|k| k.name()).collect();
    let marginal: BTreeSet<&str> = OptimizerKind::ALL
        .iter()
        .filter(|k| k.spec().marginal_approximation)
        .map(|k| k.name())
        .collect();
    for (file, text, rows) in DOCS {
        let mut listed = BTreeSet::new();
        for (anchor, cell) in rows {
            let mut found = text.lines().filter(|line| line.contains(anchor));
            let row = found
                .next()
                .unwrap_or_else(|| panic!("{file} has no row with {anchor:?}"));
            assert!(found.next().is_none(), "{file}: {anchor:?} names two rows");
            listed.extend(
                row.split('|')
                    .nth(*cell)
                    .unwrap_or_else(|| panic!("{file}: the row has no cell {cell}"))
                    .split('`')
                    .skip(1)
                    .step_by(2)
                    .filter(|name| catalog.contains(name)),
            );
        }
        assert_eq!(listed, marginal, "{file}");
    }
}
